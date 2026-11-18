package observation

import (
	"testing"
)

var testZone = [][2]float64{{0, 0}, {100, 0}, {100, 100}, {0, 100}}

func boolPointer(value bool) *bool { return &value }

func testFrame(number int64, objects []Object, shadows []ShadowTrack) Frame {
	return Frame{
		FrameNum: number, PTSNS: number * 50_000_000,
		InferenceRan: boolPointer(true), MetadataAvailable: true,
		Objects: objects, ShadowAvailable: true, ShadowTracks: shadows, Zone: testZone,
	}
}

func bike(track string, confidence float64) Object {
	detectorBox := BBox{X: 10, Y: 10, W: 80, H: 80}
	return Object{
		TrackID: track, ClassID: 0, DetectorConfidence: confidence, TrackerConfidence: .9,
		DetectedThisFrame: true, TrackerBBox: detectorBox, DetectorBBox: &detectorBox,
	}
}

func TestVisibleAndLowConfidenceAreKnown(t *testing.T) {
	classifier := NewClassifier(DefaultConfig())
	for _, test := range []struct {
		confidence float64
		reason     Reason
	}{{.8, ReasonVisible}, {.15, ReasonVisibleLowConfidence}} {
		classifier.Reset()
		decision := classifier.Classify(testFrame(1, []Object{bike("7", test.confidence)}, nil))
		if decision.Validity != Known || decision.Reason != test.reason || decision.Indicator <= 0 {
			t.Fatalf("decision=%+v", decision)
		}
	}
}

func TestWeakEvidenceRequiresStableAssociation(t *testing.T) {
	classifier := NewClassifier(DefaultConfig())
	object := bike("7", .15)
	object.TrackerConfidence = .1
	decision := classifier.Classify(testFrame(1, []Object{object}, nil))
	if decision.Validity != Unknown || decision.Reason != ReasonUnobservable {
		t.Fatalf("decision=%+v", decision)
	}
}

func TestInactiveShadowWithPersonOverlapIsOccluded(t *testing.T) {
	classifier := NewClassifier(DefaultConfig())
	classifier.Classify(testFrame(1, []Object{bike("7", .8)}, nil))
	personBox := BBox{X: 20, Y: 10, W: 50, H: 80}
	person := Object{TrackID: "9", ClassID: 3, DetectorConfidence: .8, TrackerConfidence: .9, DetectedThisFrame: true, TrackerBBox: personBox, DetectorBBox: &personBox}
	shadow := ShadowTrack{TrackID: "7", ClassID: 0, State: "inactive", RawState: 2, TrackerConfidence: .8, ConsecutiveInactiveFrames: 1, BBox: BBox{X: 10, Y: 10, W: 80, H: 80}}
	decision := classifier.Classify(testFrame(2, []Object{person}, []ShadowTrack{shadow}))
	if decision.Validity != Unknown || decision.Reason != ReasonOccluded {
		t.Fatalf("decision=%+v", decision)
	}
}

func TestInactiveShadowWithoutOccluderIsUnobservable(t *testing.T) {
	classifier := NewClassifier(DefaultConfig())
	classifier.Classify(testFrame(1, []Object{bike("7", .8)}, nil))
	shadow := ShadowTrack{TrackID: "7", ClassID: 0, State: "inactive", RawState: 2, TrackerConfidence: .8, ConsecutiveInactiveFrames: 1, BBox: BBox{X: 10, Y: 10, W: 80, H: 80}}
	decision := classifier.Classify(testFrame(2, nil, []ShadowTrack{shadow}))
	if decision.Validity != Unknown || decision.Reason != ReasonUnobservable {
		t.Fatalf("decision=%+v", decision)
	}
}

func TestShadowExpiryRequiresClearViewWindow(t *testing.T) {
	cfg := DefaultConfig()
	cfg.ClearViewFrames = 3
	classifier := NewClassifier(cfg)
	classifier.Classify(testFrame(1, []Object{bike("7", .8)}, nil))
	for frame := int64(2); frame <= 3; frame++ {
		decision := classifier.Classify(testFrame(frame, nil, nil))
		if decision.Validity != Unknown {
			t.Fatalf("frame %d decision=%+v", frame, decision)
		}
	}
	decision := classifier.Classify(testFrame(4, nil, nil))
	if decision.Validity != Known || decision.Reason != ReasonClearAbsent || decision.Indicator != 0 {
		t.Fatalf("decision=%+v", decision)
	}
}

func TestDefaultClearViewRequiresFortyConsecutiveFrames(t *testing.T) {
	classifier := NewClassifier(DefaultConfig())
	classifier.Classify(testFrame(1, []Object{bike("7", .8)}, nil))
	for frame := int64(2); frame <= 40; frame++ {
		decision := classifier.Classify(testFrame(frame, nil, nil))
		if decision.Validity != Unknown || decision.Reason != ReasonUnobservable {
			t.Fatalf("frame %d decision=%+v", frame, decision)
		}
	}
	decision := classifier.Classify(testFrame(41, nil, nil))
	if decision.Validity != Known || decision.Reason != ReasonClearAbsent || decision.Indicator != 0 {
		t.Fatalf("decision=%+v", decision)
	}
}

func TestClearViewRequiresTrustedInZoneHistory(t *testing.T) {
	classifier := NewClassifier(DefaultConfig())
	for frame := int64(1); frame <= 100; frame++ {
		decision := classifier.Classify(testFrame(frame, nil, nil))
		if decision.Validity != Unknown || decision.Reason != ReasonUnobservable {
			t.Fatalf("frame %d decision=%+v", frame, decision)
		}
	}
}

func TestMatchingActiveShadowBlocksClearView(t *testing.T) {
	cfg := DefaultConfig()
	cfg.ClearViewFrames = 2
	classifier := NewClassifier(cfg)
	classifier.Classify(testFrame(1, []Object{bike("7", .8)}, nil))
	shadow := ShadowTrack{
		TrackID: "7", ClassID: 0, State: "active", RawState: 1,
		TrackerConfidence: .8, BBox: BBox{X: 10, Y: 10, W: 80, H: 80},
	}
	for frame := int64(2); frame <= 4; frame++ {
		decision := classifier.Classify(testFrame(frame, nil, []ShadowTrack{shadow}))
		if decision.Validity != Unknown || decision.Reason != ReasonUnobservable {
			t.Fatalf("frame %d decision=%+v", frame, decision)
		}
	}
	decision := classifier.Classify(testFrame(5, nil, nil))
	if decision.Validity != Unknown {
		t.Fatalf("first clear frame decision=%+v", decision)
	}
	decision = classifier.Classify(testFrame(6, nil, nil))
	if decision.Validity != Known || decision.Reason != ReasonClearAbsent {
		t.Fatalf("second clear frame decision=%+v", decision)
	}
}

func TestOccluderRestartsClearViewWindow(t *testing.T) {
	cfg := DefaultConfig()
	cfg.ClearViewFrames = 3
	classifier := NewClassifier(cfg)
	classifier.Classify(testFrame(1, []Object{bike("7", .8)}, nil))
	for frame := int64(2); frame <= 3; frame++ {
		if got := classifier.Classify(testFrame(frame, nil, nil)); got.Validity != Unknown {
			t.Fatalf("frame %d decision=%+v", frame, got)
		}
	}
	personBox := BBox{X: 20, Y: 10, W: 50, H: 80}
	person := Object{
		TrackID: "9", ClassID: 3, DetectorConfidence: .8, TrackerConfidence: .9,
		DetectedThisFrame: true, TrackerBBox: personBox, DetectorBBox: &personBox,
	}
	if got := classifier.Classify(testFrame(4, []Object{person}, nil)); got.Validity != Unknown || got.Reason != ReasonOccluded {
		t.Fatalf("occluder decision=%+v", got)
	}
	for frame := int64(5); frame <= 6; frame++ {
		if got := classifier.Classify(testFrame(frame, nil, nil)); got.Validity != Unknown {
			t.Fatalf("frame %d decision=%+v", frame, got)
		}
	}
	if got := classifier.Classify(testFrame(7, nil, nil)); got.Validity != Known || got.Reason != ReasonClearAbsent {
		t.Fatalf("third post-occluder clear frame decision=%+v", got)
	}
}

func TestInferenceSkipAndMissingMetadataFailClosed(t *testing.T) {
	classifier := NewClassifier(DefaultConfig())
	missing := testFrame(1, nil, nil)
	missing.InferenceRan = nil
	if got := classifier.Classify(missing); got.Validity != Unknown || got.Reason != ReasonMetadataMissing {
		t.Fatalf("missing=%+v", got)
	}
	skipped := testFrame(2, nil, nil)
	skipped.InferenceRan = boolPointer(false)
	if got := classifier.Classify(skipped); got.Validity != Unknown || got.Reason != ReasonInferenceSkipped {
		t.Fatalf("skipped=%+v", got)
	}
}

func TestFrameGapAndUnknownTrackerStateFailClosed(t *testing.T) {
	classifier := NewClassifier(DefaultConfig())
	classifier.Classify(testFrame(1, []Object{bike("7", .8)}, nil))
	if got := classifier.Classify(testFrame(3, nil, nil)); got.Reason != ReasonDiscontinuity || !got.TrustReset {
		t.Fatalf("gap=%+v", got)
	}
	unknownState := testFrame(4, nil, []ShadowTrack{{TrackID: "7", ClassID: 0, State: "future", RawState: 99, TrackerConfidence: .8, BBox: BBox{X: 1, Y: 1, W: 2, H: 2}}})
	if got := classifier.Classify(unknownState); got.Reason != ReasonMalformed {
		t.Fatalf("unknown state=%+v", got)
	}
}

func TestDiscontinuityWithoutTrustedBikeDoesNotClaimTrustReset(t *testing.T) {
	classifier := NewClassifier(DefaultConfig())
	classifier.Classify(testFrame(1, nil, nil))
	got := classifier.Classify(testFrame(3, nil, nil))
	if got.Reason != ReasonDiscontinuity || got.TrustReset {
		t.Fatalf("decision=%+v", got)
	}
}

func TestClassifierConfigDigestIsStableAndComplete(t *testing.T) {
	first := DefaultConfig()
	second := DefaultConfig()
	// Rebuild maps in another insertion order; map iteration must not matter.
	second.BikeClasses = classSet(1, 0)
	second.OccluderClasses = classSet(8, 7, 5, 4, 3)
	if got, want := ConfigSHA256(second), ConfigSHA256(first); got != want {
		t.Fatalf("equivalent config digests differ: got %s want %s", got, want)
	}
	second.ClearViewFrames++
	if ConfigSHA256(second) == ConfigSHA256(first) {
		t.Fatal("clear-view tuning did not change classifier digest")
	}
}

func TestCoveredUncoveredClassFlipPreservesContinuity(t *testing.T) {
	classifier := NewClassifier(DefaultConfig())
	classifier.Classify(testFrame(1, []Object{bike("7", .8)}, nil))
	flipped := bike("7", .8)
	flipped.ClassID = 1
	if got := classifier.Classify(testFrame(2, []Object{flipped}, nil)); got.Validity != Known || got.Reason != ReasonVisible {
		t.Fatalf("class flip lost continuity: %+v", got)
	}
	prediction := flipped
	prediction.DetectedThisFrame = false
	prediction.DetectorBBox = nil
	if got := classifier.Classify(testFrame(3, []Object{prediction}, nil)); got.Validity != Known || got.Reason != ReasonTrackerPrediction {
		t.Fatalf("class-flipped prediction lost continuity: %+v", got)
	}
	personBox := BBox{X: 20, Y: 10, W: 50, H: 80}
	person := Object{TrackID: "9", ClassID: 3, DetectorConfidence: .8, TrackerConfidence: .9, DetectedThisFrame: true, TrackerBBox: personBox, DetectorBBox: &personBox}
	shadow := ShadowTrack{TrackID: "7", ClassID: 0, State: "inactive", RawState: 2, TrackerConfidence: .8, BBox: BBox{X: 10, Y: 10, W: 80, H: 80}}
	if got := classifier.Classify(testFrame(4, []Object{person}, []ShadowTrack{shadow})); got.Validity != Unknown || got.Reason != ReasonOccluded {
		t.Fatalf("class-flipped shadow lost identity: %+v", got)
	}
}

func TestSameTrackImplausibleGeometryFailsClosed(t *testing.T) {
	classifier := NewClassifier(DefaultConfig())
	classifier.Classify(testFrame(1, []Object{bike("7", .8)}, nil))
	reused := bike("7", .8)
	reused.ClassID = 1
	reused.TrackerBBox = BBox{X: 1000, Y: 1000, W: 20, H: 20}
	reused.DetectorBBox = &BBox{X: 1000, Y: 1000, W: 20, H: 20}
	if got := classifier.Classify(testFrame(2, []Object{reused}, nil)); got.Reason != ReasonDiscontinuity {
		t.Fatalf("implausible reuse=%+v", got)
	}
}

func TestBoundedTrackerPredictionIsKnown(t *testing.T) {
	classifier := NewClassifier(DefaultConfig())
	classifier.Classify(testFrame(1, []Object{bike("7", .8)}, nil))
	prediction := bike("7", -.1)
	prediction.DetectedThisFrame = false
	prediction.DetectorBBox = nil
	decision := classifier.Classify(testFrame(2, []Object{prediction}, nil))
	if decision.Validity != Known || decision.Reason != ReasonTrackerPrediction {
		t.Fatalf("decision=%+v", decision)
	}
}

func TestOnlyTrustedTrajectoryCanConfirmDeparture(t *testing.T) {
	classifier := NewClassifier(DefaultConfig())
	outside := bike("7", .8)
	outside.TrackerBBox = BBox{X: 120, Y: 10, W: 20, H: 20}
	outside.DetectorBBox = &BBox{X: 120, Y: 10, W: 20, H: 20}
	if got := classifier.Classify(testFrame(1, []Object{outside}, nil)); got.Validity != Unknown {
		t.Fatalf("unseen outside bike cannot prove departure: %+v", got)
	}

	classifier.Reset()
	classifier.Classify(testFrame(1, []Object{bike("7", .8)}, nil))
	decision := classifier.Classify(testFrame(2, []Object{outside}, nil))
	if decision.Validity != Known || decision.Reason != ReasonClearDeparture || decision.Indicator != 0 {
		t.Fatalf("trusted trajectory did not prove departure: %+v", decision)
	}
	decision = classifier.Classify(testFrame(3, nil, nil))
	if decision.Validity != Known || decision.Reason != ReasonClearDeparture {
		t.Fatalf("confirmed departure was not retained: %+v", decision)
	}
}

func TestOutsideDifferentTrackCannotInheritDepartureHistory(t *testing.T) {
	classifier := NewClassifier(DefaultConfig())
	classifier.Classify(testFrame(1, []Object{bike("A", .8)}, nil))

	outsideB := bike("B", .8)
	outsideB.TrackerBBox = BBox{X: 120, Y: 10, W: 20, H: 20}
	outsideB.DetectorBBox = &BBox{X: 120, Y: 10, W: 20, H: 20}
	for frame := int64(2); frame <= 3; frame++ {
		got := classifier.Classify(testFrame(frame, []Object{outsideB}, nil))
		if got.Validity != Unknown || got.Reason != ReasonUnobservable {
			t.Fatalf("frame %d outside track inherited departure history: %+v", frame, got)
		}
	}

	// The original in-zone identity still owns the history and may prove its own
	// departure; B never replaced it.
	outsideA := outsideB
	outsideA.TrackID = "A"
	got := classifier.Classify(testFrame(4, []Object{outsideA}, nil))
	if got.Validity != Known || got.Reason != ReasonClearDeparture {
		t.Fatalf("original identity history was not preserved: %+v", got)
	}
}
