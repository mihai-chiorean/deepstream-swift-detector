package main

import (
	"context"
	"math"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/mihai-chiorean/dwellfsm"
	"github.com/mihai-chiorean/deepstream-swift-detector/notifier/eventfeed"
)

func TestDetectionRegistrationInvertsSimilarityTransform(t *testing.T) {
	transform := sceneRegistrationTransform{
		TranslationX: 50, TranslationY: -20,
		RotationDegrees: 3, Scale: 1.02,
	}
	reference := detection{X: 100, Y: 200, W: 80, H: 40}
	forward := func(x, y float64) (float64, float64) {
		radians := transform.RotationDegrees * math.Pi / 180
		a, b := transform.Scale*math.Cos(radians), transform.Scale*math.Sin(radians)
		return a*x - b*y + transform.TranslationX, b*x + a*y + transform.TranslationY
	}
	corners := [][2]float64{{reference.X, reference.Y}, {reference.X + reference.W, reference.Y}, {reference.X, reference.Y + reference.H}, {reference.X + reference.W, reference.Y + reference.H}}
	minX, minY, maxX, maxY := math.Inf(1), math.Inf(1), math.Inf(-1), math.Inf(-1)
	for _, corner := range corners {
		x, y := forward(corner[0], corner[1])
		minX, minY = math.Min(minX, x), math.Min(minY, y)
		maxX, maxY = math.Max(maxX, x), math.Max(maxY, y)
	}
	observed := detection{X: minX, Y: minY, W: maxX - minX, H: maxY - minY}
	registered, ok := observed.registered(transform)
	if !ok {
		t.Fatal("valid similarity transform was rejected")
	}
	// Recover the reference AABB rather than applying a second AABB envelope.
	if math.Abs((registered.X+registered.W/2)-(reference.X+reference.W/2)) > 1e-6 ||
		math.Abs((registered.Y+registered.H/2)-(reference.Y+reference.H/2)) > 1e-6 {
		t.Fatalf("registered center = (%.3f, %.3f), want (%.3f, %.3f)", registered.X+registered.W/2, registered.Y+registered.H/2, reference.X+reference.W/2, reference.Y+reference.H/2)
	}
	if math.Abs(registered.W-reference.W) > 1e-6 || math.Abs(registered.H-reference.H) > 1e-6 {
		t.Fatalf("registered size = %.3fx%.3f, want %.3fx%.3f", registered.W, registered.H, reference.W, reference.H)
	}
}

func TestDetectionRegistrationKeepsNarrowPersonGeometryUsable(t *testing.T) {
	transform := sceneRegistrationTransform{RotationDegrees: 15, Scale: 1}
	observed := detection{X: 100, Y: 50, W: 10, H: 100}
	registered, ok := observed.registered(transform)
	if !ok {
		t.Fatal("narrow positive detection was rejected")
	}
	if math.Abs(registered.W-observed.W) > 1e-9 || math.Abs(registered.H-observed.H) > 1e-9 {
		t.Fatalf("fallback size = %.3fx%.3f, want %.3fx%.3f", registered.W, registered.H, observed.W, observed.H)
	}
}

func TestMalformedDetectionClosesSceneGateAndSurfacesHealthReason(t *testing.T) {
	z := &loadedZones{schema: zoneSpecSchema, revision: 1, cameraID: "driveway", contentHash: "geometry"}
	scene := newSceneGate(discardLog(), z, nil, nil, nil, nil, nil, nil, nil)
	validity := &sceneValidityWire{Level: "valid", Reason: "registered", ZoneSpec: ackForZones(z), Scale: 1}
	updated := (&spatialPipeline{log: discardLog(), scene: scene}).onFrame(z, frame{
		FrameNum: 1, SceneValidity: validity,
		Detections: []detection{{ClassID: classPerson, X: 10, Y: 10, W: -1, H: 20}},
	}, time.Unix(1, 0))
	if updated {
		t.Fatal("malformed detection unexpectedly updated spatial state")
	}
	status := scene.status(z)
	if scene.isValid() || status.Level != "suspect" || status.Reason != "invalid_detection_geometry" {
		t.Fatalf("scene status after malformed detection = %+v", status)
	}
}

func TestSceneGateRequiresExactAckAndReturnsValidTranslation(t *testing.T) {
	z := &loadedZones{
		schema: zoneSpecSchema, revision: 7, cameraID: "driveway",
		contentHash: "abc123",
	}
	g := newSceneGate(discardLog(), z, nil, nil, nil, nil, nil, nil, nil)
	now := time.Unix(1, 0)
	validity := &sceneValidityWire{
		Level: "valid", Reason: "small_translation_auto_applied",
		ZoneSpec: ackForZones(z), TranslationX: 3.25, TranslationY: -1.5,
		Scale: 1,
	}
	allowed, transform := g.allowFrame(z, validity, now)
	if !allowed || transform.TranslationX != 3.25 || transform.TranslationY != -1.5 || transform.Scale != 1 {
		t.Fatalf("allowed/transform = %v %+v", allowed, transform)
	}
	if !g.isValid() {
		t.Fatal("exact ack should open spatial gate")
	}

	mismatch := *validity
	mismatch.ZoneSpec.ContentSHA256 = "different"
	allowed, _ = g.allowFrame(z, &mismatch, now.Add(time.Second))
	if allowed || g.isValid() {
		t.Fatal("hash mismatch must freeze spatial gate")
	}
	if got := g.status(z).Reason; got != "zone_spec_ack_mismatch" {
		t.Fatalf("reason = %q", got)
	}
}

func TestSceneGatePagesOnlyExactPhysicalInvalidityOncePerEpisode(t *testing.T) {
	z := &loadedZones{
		schema: zoneSpecSchema, revision: 1, cameraID: "driveway",
		contentHash: "hash",
	}
	pushes := make(chan dwellfsm.Event, 1)
	emitter := func(_ context.Context, event dwellfsm.Event) error {
		pushes <- event
		return nil
	}
	g := newSceneGate(discardLog(), z, nil, nil, nil, nil, nil, nil, emitter)
	now := time.Unix(1, 0)
	if allowed, _ := g.allowFrame(z, nil, now); allowed {
		t.Fatal("missing validity metadata must freeze")
	}
	if allowed, _ := g.allowFrame(z, nil, now.Add(time.Second)); allowed {
		t.Fatal("repeated missing metadata must remain frozen")
	}
	select {
	case event := <-pushes:
		t.Fatalf("missing metadata made a physical-displacement claim: %+v", event)
	case <-time.After(20 * time.Millisecond):
	}

	valid := &sceneValidityWire{Level: "valid", Reason: "registered", ZoneSpec: ackForZones(z), Scale: 1}
	if allowed, _ := g.allowFrame(z, valid, now.Add(2*time.Second)); !allowed {
		t.Fatal("valid exact ack should recover")
	}
	suspect := &sceneValidityWire{Level: "suspect", Reason: "landmark_evidence_unavailable", ZoneSpec: ackForZones(z), Scale: 1}
	if allowed, _ := g.allowFrame(z, suspect, now.Add(2500*time.Millisecond)); allowed {
		t.Fatal("weak landmark evidence must freeze")
	}
	select {
	case event := <-pushes:
		t.Fatalf("suspect evidence made a physical-displacement claim: %+v", event)
	case <-time.After(20 * time.Millisecond):
	}
	if got := g.status(z).Level; got != "suspect" {
		t.Fatalf("weak evidence gate level = %q, want suspect", got)
	}
	invalid := &sceneValidityWire{Level: "invalid", Reason: "large_translation_detected", ZoneSpec: ackForZones(z), Scale: 1}
	if allowed, _ := g.allowFrame(z, invalid, now.Add(3*time.Second)); allowed {
		t.Fatal("physical displacement must freeze")
	}
	select {
	case event := <-pushes:
		if event.Metadata["alert"] != "camera_scene_moved" {
			t.Fatalf("confirmed displacement alert = %q, want camera_scene_moved", event.Metadata["alert"])
		}
	case <-time.After(time.Second):
		t.Fatal("confirmed physical displacement did not page")
	}
	g.allowFrame(z, invalid, now.Add(4*time.Second))
	select {
	case event := <-pushes:
		t.Fatalf("repeated physical invalidity paged again: %+v", event)
	case <-time.After(20 * time.Millisecond):
	}
}

func TestSceneGateKeepsAutomaticRegistrationCandidateDiagnosticThenReopens(t *testing.T) {
	z := &loadedZones{schema: zoneSpecSchema, revision: 11, cameraID: "driveway", contentHash: "auto"}
	hub := eventfeed.NewHub()
	diagnostics, cancel := hub.Subscribe()
	defer cancel()
	pushes := make(chan dwellfsm.Event, 1)
	g := newSceneGate(discardLog(), z, nil, nil, nil, nil, hub, nil,
		func(_ context.Context, event dwellfsm.Event) error { pushes <- event; return nil })
	pending := &sceneValidityWire{
		Level: "suspect", Reason: "automatic_registration_requires_confirmation",
		ZoneSpec: ackForZones(z), TranslationX: 20, RotationDegrees: 1, Scale: 1.01,
	}
	if allowed, _ := g.allowFrame(z, pending, time.Unix(1, 0)); allowed {
		t.Fatal("recovery confirmation must remain fail closed")
	}
	select {
	case event := <-diagnostics:
		if event.Metadata["alert"] != "camera_scene_suspect" ||
			event.Metadata["reason"] != "detector_suspect:automatic_registration_requires_confirmation" {
			t.Fatalf("probationary diagnostic = %+v", event.Metadata)
		}
	case <-time.After(time.Second):
		t.Fatal("automatic-registration candidate emitted no diagnostic")
	}
	g.allowFrame(z, pending, time.Unix(2, 0))
	select {
	case event := <-diagnostics:
		t.Fatalf("repeated confirmation emitted another diagnostic: %+v", event)
	case <-time.After(20 * time.Millisecond):
	}
	select {
	case event := <-pushes:
		t.Fatalf("probationary automatic registration paged camera moved: %+v", event)
	case <-time.After(20 * time.Millisecond):
	}

	accepted := *pending
	accepted.Level = "valid"
	accepted.Reason = "automatic_registration_applied"
	// Production's rapid recheck may take roughly 30 seconds. The candidate is
	// diagnostic-only for that whole interval and still reopens cleanly.
	if allowed, transform := g.allowFrame(z, &accepted, time.Unix(31, 0)); !allowed || transform.Scale != 1.01 {
		t.Fatalf("accepted recovery remained closed: allowed=%v transform=%+v", allowed, transform)
	}
	if !g.isValid() {
		t.Fatal("accepted recovery did not reopen the spatial gate")
	}
	select {
	case event := <-diagnostics:
		if event.Metadata["alert"] != "camera_scene_restored" {
			t.Fatalf("recovery diagnostic = %q, want camera_scene_restored", event.Metadata["alert"])
		}
	case <-time.After(time.Second):
		t.Fatal("accepted recovery emitted no diagnostic")
	}
	select {
	case event := <-pushes:
		t.Fatalf("self-recovered automatic registration paged: %+v", event)
	case <-time.After(20 * time.Millisecond):
	}
}

func TestOnFrameAppliesRotatedRegistrationBeforeZoneDecision(t *testing.T) {
	noop := dwellfsm.MachineSinkFunc(func(dwellfsm.Event) {})
	newMachines := func() (*dwellfsm.Machine, *dwellfsm.Machine) {
		bike, err := dwellfsm.New(dwellfsm.Config{
			EMAAlpha: 1, EnterThreshold: 0.5, ExitThreshold: 0.25,
			DwellBeforeGone: time.Second, RateLimit: time.Second,
		}, noop, time.Now)
		if err != nil {
			t.Fatal(err)
		}
		person, err := dwellfsm.New(personMachineConfig(), noop, time.Now)
		if err != nil {
			t.Fatal(err)
		}
		return bike, person
	}
	z := &loadedZones{
		schema: zoneSpecSchema, revision: 1, cameraID: "driveway", contentHash: "rotation",
		bikePoly:   [][2]float64{{40, 40}, {60, 40}, {60, 60}, {40, 60}},
		bufferPoly: [][2]float64{{30, 30}, {70, 30}, {70, 70}, {30, 70}},
	}
	transform := sceneRegistrationTransform{
		TranslationX: 200, TranslationY: 30, RotationDegrees: 5, Scale: 1.02,
	}
	forward := func(x, y float64) (float64, float64) {
		radians := transform.RotationDegrees * math.Pi / 180
		a, b := transform.Scale*math.Cos(radians), transform.Scale*math.Sin(radians)
		return a*x - b*y + transform.TranslationX, b*x + a*y + transform.TranslationY
	}
	referenceCorners := [][2]float64{{40, 40}, {60, 40}, {40, 60}, {60, 60}}
	minX, minY, maxX, maxY := math.Inf(1), math.Inf(1), math.Inf(-1), math.Inf(-1)
	for _, corner := range referenceCorners {
		x, y := forward(corner[0], corner[1])
		minX, minY = math.Min(minX, x), math.Min(minY, y)
		maxX, maxY = math.Max(maxX, x), math.Max(maxY, y)
	}
	observed := detection{
		ClassID: classCoveredMotorcycle, Confidence: 0.9,
		X: minX, Y: minY, W: maxX - minX, H: maxY - minY,
	}
	validity := &sceneValidityWire{
		Level: "valid", Reason: "automatic_registration_applied", ZoneSpec: ackForZones(z),
		TranslationX: transform.TranslationX, TranslationY: transform.TranslationY,
		RotationDegrees: transform.RotationDegrees, Scale: transform.Scale,
	}

	registeredBike, registeredPerson := newMachines()
	scene := newSceneGate(discardLog(), z, registeredBike, registeredPerson, nil, nil, nil, nil, nil)
	(&spatialPipeline{log: discardLog(), cfg: config{ConfidenceMin: 0.3}, bikeM: registeredBike, personM: registeredPerson, scene: scene}).onFrame(z,
		frame{SceneValidity: validity, Detections: []detection{observed}}, time.Unix(1, 0))
	if registeredBike.State() != dwellfsm.StatePresent {
		t.Fatal("registered detection did not enter the reference motorcycle zone")
	}

	unregisteredBike, unregisteredPerson := newMachines()
	(&spatialPipeline{log: discardLog(), cfg: config{ConfidenceMin: 0.3}, bikeM: unregisteredBike, personM: unregisteredPerson}).onFrame(z,
		frame{Detections: []detection{observed}}, time.Unix(1, 0))
	if unregisteredBike.State() != dwellfsm.StateAbsent {
		t.Fatal("observed coordinates unexpectedly entered the reference zone without registration")
	}
}

func TestSceneGateSuppressesExpectedPropagationMismatchButAlertsExactInvalidSpec(t *testing.T) {
	oldZones := &loadedZones{
		schema: zoneSpecSchema, revision: 1, cameraID: "driveway", contentHash: "old",
	}
	newZones := &loadedZones{
		schema: zoneSpecSchema, revision: 2, cameraID: "driveway", contentHash: "new",
	}
	var pushes atomic.Int32
	g := newSceneGate(discardLog(), oldZones, nil, nil, nil, nil, nil, nil,
		func(context.Context, dwellfsm.Event) error { pushes.Add(1); return nil })
	g.configurationReloaded(newZones, time.Unix(10, 0))

	oldFrame := &sceneValidityWire{Level: "valid", Reason: "registered", ZoneSpec: ackForZones(oldZones), Scale: 1}
	if allowed, _ := g.allowFrame(newZones, oldFrame, time.Unix(11, 0)); allowed {
		t.Fatal("old detector acknowledgement must remain fail-closed during propagation")
	}
	time.Sleep(10 * time.Millisecond)
	if pushes.Load() != 0 {
		t.Fatalf("planned propagation mismatch pushed %d alerts, want 0", pushes.Load())
	}

	exactInvalid := &sceneValidityWire{
		Level: "invalid", Reason: "large_translation_detected",
		ZoneSpec: ackForZones(newZones), Scale: 1,
	}
	if allowed, _ := g.allowFrame(newZones, exactInvalid, time.Unix(12, 0)); allowed {
		t.Fatal("physical invalidity under exact new spec must remain closed")
	}
	deadline := time.Now().Add(time.Second)
	for pushes.Load() != 1 && time.Now().Before(deadline) {
		time.Sleep(time.Millisecond)
	}
	if pushes.Load() != 1 {
		t.Fatalf("exact invalid new spec pushes = %d, want 1", pushes.Load())
	}
}

func TestSceneReloadSerializesWithFrameMachineAccess(t *testing.T) {
	noop := dwellfsm.MachineSinkFunc(func(dwellfsm.Event) {})
	bikeM, err := dwellfsm.New(dwellfsm.Config{
		EMAAlpha: 0.5, EnterThreshold: 0.5, ExitThreshold: 0.25,
		DwellBeforeGone: time.Second, RateLimit: time.Second,
	}, noop, time.Now)
	if err != nil {
		t.Fatalf("build bike machine: %v", err)
	}
	personM, err := dwellfsm.New(personMachineConfig(), noop, time.Now)
	if err != nil {
		t.Fatalf("build person machine: %v", err)
	}

	poly := [][2]float64{{0, 0}, {100, 0}, {100, 100}, {0, 100}}
	z := &loadedZones{
		schema: zoneSpecSchema, revision: 1, cameraID: "driveway", contentHash: "hash",
		bikePoly: poly, bufferPoly: poly,
	}
	var zones atomic.Pointer[loadedZones]
	zones.Store(z)
	scene := newSceneGate(discardLog(), z, bikeM, personM, nil, nil, nil, nil, nil)
	validity := &sceneValidityWire{
		Level: "valid", Reason: "registered", ZoneSpec: ackForZones(z), Scale: 1,
	}
	fr := frame{SceneValidity: validity}
	cfg := config{ConfidenceMin: 0.3}

	// This deliberately drives Reset against Update/State from separate
	// goroutines. Under -race it guards dwellfsm's external-synchronization
	// requirement as well as the ordering invariant enforced by spatialMu.
	pipeline := &spatialPipeline{log: discardLog(), cfg: cfg, zones: &zones, bikeM: bikeM, personM: personM, scene: scene}
	var wg sync.WaitGroup
	wg.Add(2)
	go func() {
		defer wg.Done()
		for i := 0; i < 1000; i++ {
			fr.FrameNum = int64(i)
			at := time.Unix(0, int64(i+1))
			pipeline.processSpatialFrame(fr, at, at)
		}
	}()
	go func() {
		defer wg.Done()
		for i := 0; i < 1000; i++ {
			scene.configurationReloaded(z, time.Unix(1, int64(i)))
		}
	}()
	wg.Wait()
}
