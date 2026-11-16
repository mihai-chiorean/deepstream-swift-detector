package main

import (
	"testing"
	"time"
)

// The frame clock is what makes the presence machines run on event time. These
// tests pin the three repairs it may apply (fallback, skew rejection, clamp)
// and the frame-number continuity accounting.

func TestFrameClockUsesDetectorTimestamp(t *testing.T) {
	m := &notifierMetrics{}
	c := &frameClock{metrics: m}
	arrival := time.Unix(1_700_000_000, 0)
	emit := arrival.Add(-40 * time.Millisecond) // normal transport delay

	got := c.observe(frame{FrameNum: 1, TimestampMs: emit.UnixMilli()}, arrival)

	if !got.Equal(time.UnixMilli(emit.UnixMilli())) {
		t.Fatalf("expected detector emit time %v, got %v", emit, got)
	}
	if n := m.frameTimestampFallback.Load(); n != 0 {
		t.Fatalf("expected no fallback, counted %d", n)
	}
}

func TestFrameClockFallsBackWhenTimestampMissing(t *testing.T) {
	m := &notifierMetrics{}
	c := &frameClock{metrics: m}
	arrival := time.Unix(1_700_000_000, 0)

	got := c.observe(frame{FrameNum: 1}, arrival)

	if !got.Equal(arrival) {
		t.Fatalf("expected arrival fallback %v, got %v", arrival, got)
	}
	if n := m.frameTimestampFallback.Load(); n != 1 {
		t.Fatalf("expected 1 fallback, counted %d", n)
	}
}

func TestFrameClockFallsBackOnImplausibleSkew(t *testing.T) {
	m := &notifierMetrics{}
	c := &frameClock{metrics: m}
	arrival := time.Unix(1_700_000_000, 0)
	// A detector with a broken clock: an hour in the future.
	broken := arrival.Add(time.Hour)

	got := c.observe(frame{FrameNum: 1, TimestampMs: broken.UnixMilli()}, arrival)

	if !got.Equal(arrival) {
		t.Fatalf("expected arrival fallback %v, got %v", arrival, got)
	}
	if n := m.frameTimestampFallback.Load(); n != 1 {
		t.Fatalf("expected 1 fallback, counted %d", n)
	}
}

func TestFrameClockClampsBackwardsTimestamp(t *testing.T) {
	m := &notifierMetrics{}
	c := &frameClock{metrics: m}
	arrival := time.Unix(1_700_000_000, 0)

	first := c.observe(frame{FrameNum: 1, TimestampMs: arrival.UnixMilli()}, arrival)
	// Second frame reports an earlier emit time (NTP step backwards). dwellfsm
	// would drop it as out-of-order; the clock clamps so the sample still
	// contributes.
	second := c.observe(frame{FrameNum: 2, TimestampMs: arrival.Add(-2 * time.Second).UnixMilli()}, arrival.Add(50*time.Millisecond))

	if second.Before(first) {
		t.Fatalf("clamp failed: second %v precedes first %v", second, first)
	}
	if !second.Equal(first) {
		t.Fatalf("expected clamp to last accepted timestamp %v, got %v", first, second)
	}
	if n := m.frameTimestampClamped.Load(); n != 1 {
		t.Fatalf("expected 1 clamp, counted %d", n)
	}
}

func TestFrameClockCountsGapsAndRestarts(t *testing.T) {
	m := &notifierMetrics{}
	c := &frameClock{metrics: m}
	base := time.Unix(1_700_000_000, 0)
	obs := func(num int64, at time.Time) {
		c.observe(frame{FrameNum: num, TimestampMs: at.UnixMilli()}, at)
	}

	obs(10, base)
	obs(11, base.Add(50*time.Millisecond))  // consecutive: nothing counted
	obs(15, base.Add(100*time.Millisecond)) // gap of 3 missed frames
	obs(2, base.Add(150*time.Millisecond))  // regression: detector rebuilt its pipeline
	obs(3, base.Add(200*time.Millisecond))  // consecutive again after reseed

	if n := m.frameGaps.Load(); n != 1 {
		t.Fatalf("expected 1 gap, counted %d", n)
	}
	if n := m.framesMissed.Load(); n != 3 {
		t.Fatalf("expected 3 missed frames, counted %d", n)
	}
	if n := m.detectorRestarts.Load(); n != 1 {
		t.Fatalf("expected 1 restart, counted %d", n)
	}
}

func TestFrameClockIgnoresLegacyZeroFrameNumbers(t *testing.T) {
	m := &notifierMetrics{}
	c := &frameClock{metrics: m}
	base := time.Unix(1_700_000_000, 0)
	obs := func(num int64, at time.Time) {
		c.observe(frame{FrameNum: num, TimestampMs: at.UnixMilli()}, at)
	}

	// Old detector schema: zero-detection frames report frameNum 0. They must
	// not seed continuity, register gaps, or read as restarts.
	obs(40, base)
	obs(0, base.Add(50*time.Millisecond))
	obs(0, base.Add(100*time.Millisecond))
	obs(41, base.Add(150*time.Millisecond))

	if n := m.frameGaps.Load(); n != 0 {
		t.Fatalf("expected no gaps across legacy frames, counted %d", n)
	}
	if n := m.detectorRestarts.Load(); n != 0 {
		t.Fatalf("expected no restarts across legacy frames, counted %d", n)
	}
	if n := m.framesMissed.Load(); n != 0 {
		t.Fatalf("expected no missed frames, counted %d", n)
	}
}

func TestFrameClockMachineIntegration(t *testing.T) {
	// End-to-end shape of the original bug: a stalled transport delivering a
	// burst must not compress dwell time. Feed the machine via the clock's
	// output and confirm the machine sees emit-spaced time, not delivery time.
	m := &notifierMetrics{}
	c := &frameClock{metrics: m}
	base := time.Unix(1_700_000_000, 0)

	// 30 frames emitted 1s apart by the detector, all delivered in the same
	// arrival millisecond (burst after a stall).
	arrival := base.Add(30 * time.Second)
	var last time.Time
	for i := 0; i < 30; i++ {
		emit := base.Add(time.Duration(i) * time.Second)
		last = c.observe(frame{FrameNum: int64(i + 1), TimestampMs: emit.UnixMilli()}, arrival)
	}

	span := last.Sub(base)
	if span != 29*time.Second {
		t.Fatalf("expected 29s of machine-visible time across the burst, got %v", span)
	}
}
