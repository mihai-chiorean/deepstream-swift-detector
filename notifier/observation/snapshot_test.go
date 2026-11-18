package observation

import "testing"

func TestClassifierSnapshotRoundTripPreservesNextDecision(t *testing.T) {
	classifier := NewClassifier(DefaultConfig())
	first := testFrame(1, []Object{bike("7", .8)}, nil)
	if got := classifier.Classify(first); got.Validity != Known {
		t.Fatalf("initial decision=%+v", got)
	}
	snapshot := classifier.Snapshot()
	restored := NewClassifier(DefaultConfig())
	if err := restored.RestoreSnapshot(snapshot); err != nil {
		t.Fatal(err)
	}
	next := testFrame(2, nil, []ShadowTrack{{
		TrackID: "7", ClassID: 0, State: "inactive", RawState: 2,
		TrackerConfidence: .8, ConsecutiveInactiveFrames: 1,
		BBox: BBox{X: 10, Y: 10, W: 80, H: 80},
	}})
	if got, want := restored.Classify(next), classifier.Classify(next); got != want {
		t.Fatalf("restored next decision=%+v want %+v", got, want)
	}
}

func TestClassifierSnapshotRejectsTrustedStateWithoutSequence(t *testing.T) {
	snapshot := ClassifierSnapshot{
		Version: ClassifierSnapshotVersion, HaveTrusted: true,
		TrustedTrackID: "7", TrustedBBox: BBox{X: 1, Y: 1, W: 2, H: 2},
		TrustedSeenInZone: true,
	}
	if err := snapshot.Validate(); err == nil {
		t.Fatal("invalid trusted snapshot was accepted")
	}
}

func TestClassifierSnapshotWithoutTrustRoundTrips(t *testing.T) {
	classifier := NewClassifier(DefaultConfig())
	classifier.Classify(testFrame(1, nil, nil))
	snapshot := classifier.Snapshot()
	if err := snapshot.Validate(); err != nil {
		t.Fatal(err)
	}
	restored := NewClassifier(DefaultConfig())
	if err := restored.RestoreSnapshot(snapshot); err != nil {
		t.Fatal(err)
	}
	if got := restored.Snapshot(); got != snapshot {
		t.Fatalf("round trip=%+v want %+v", got, snapshot)
	}
}

func TestClassifierSnapshotAfterTrustResetIsCanonical(t *testing.T) {
	classifier := NewClassifier(DefaultConfig())
	classifier.Classify(testFrame(1, []Object{bike("7", .8)}, nil))
	classifier.Classify(testFrame(3, nil, nil))
	snapshot := classifier.Snapshot()
	if snapshot.HaveTrusted {
		t.Fatal("discontinuity preserved trust")
	}
	if err := snapshot.Validate(); err != nil {
		t.Fatalf("post-reset snapshot is not canonical: %v", err)
	}
	classifier.Classify(Frame{FrameNum: -1, PTSNS: -1})
	if err := classifier.Snapshot().Validate(); err != nil {
		t.Fatalf("missing-metadata snapshot is not canonical: %v", err)
	}
}
