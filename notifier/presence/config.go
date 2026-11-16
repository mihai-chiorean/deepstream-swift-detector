// Package presence owns the production dwellfsm configuration shared by the
// notifier and offline temporal replay. Keeping these constructors outside the
// notifier's package main prevents evaluation from drifting onto copied
// thresholds.
package presence

import (
	"time"

	"github.com/mihai-chiorean/dwellfsm"
)

const (
	// EMAAlpha is the fixed-alpha fallback: dwellfsm uses it for a machine's
	// first sample (before dt is known); every later sample uses the
	// time-aware alpha derived from the stream's EMATimeConstant.
	EMAAlpha = 0.05
	// BikeEMATimeConstant makes the bike EMA wall-clock-aware, matching the
	// person stream. Chosen for exact equivalence with the previous fixed
	// alpha at the nominal 20 fps: alpha(dt) = 1-exp(-dt/tau), and
	// 1-exp(-50ms/975ms) = 0.0500. At the observed 19-23 fps range the old
	// fixed alpha drifted the effective smoothing time by ±10% with frame
	// rate — exactly the defect this removes. Changing this constant changes
	// ProductionConfigSHA256, so older checkpoints are rejected as
	// incompatible and the machine cold-starts once (fail-safe).
	BikeEMATimeConstant = 975 * time.Millisecond
	// BikeAsymmetricAttackAlpha is the shadow candidate's rising-edge alpha.
	// BikeAsymmetricReleaseAlpha deliberately stays equal to the production
	// EMA alpha: this experiment isolates faster entry without also delaying
	// ABSENT/GONE. The upstream default release (0.02) is not used here because
	// it would add roughly four seconds of exit lag at 20 fps.
	// NOTE: the asymmetric candidate is sample-rate (not wall-clock) aware
	// upstream, while production is now time-aware; shadow comparisons are
	// only meaningful at steady frame rate until dwellfsm fixes that.
	BikeAsymmetricAttackAlpha  = 0.30
	BikeAsymmetricReleaseAlpha = EMAAlpha
	BikeEnterThreshold         = 0.25
	BikeExitThreshold          = 0.05
	BikeAbsenceWindow          = 60 * time.Second
	PersonDwellWindow          = 15 * time.Second
	RateLimit                  = 5 * time.Minute

	PersonEMATimeConstant = 5 * time.Second
	PersonEnterThreshold  = 0.35
	PersonExitThreshold   = 0.20
)

var (
	// ObjectClass remains "motorcycle" for backward-compatible event identity,
	// even though both covered and uncovered detector classes feed this stream.
	BikeStreamID   = dwellfsm.StreamID{CameraID: "driveway", ZoneID: "motorcycle-zone", ObjectClass: "motorcycle"}
	PersonStreamID = dwellfsm.StreamID{CameraID: "driveway", ZoneID: "motorcycle-buffer-zone", ObjectClass: "person"}
)

// BikeConfig returns the exact dwellfsm configuration used by production.
func BikeConfig() dwellfsm.Config {
	return dwellfsm.Config{
		EMAAlpha:        EMAAlpha,
		EMATimeConstant: BikeEMATimeConstant,
		EnterThreshold:  BikeEnterThreshold,
		ExitThreshold:   BikeExitThreshold,
		DwellBeforeGone: BikeAbsenceWindow,
		RateLimit:       RateLimit,
	}
}

// PersonConfig returns the exact dwellfsm configuration used by production.
func PersonConfig() dwellfsm.Config {
	return dwellfsm.Config{
		EMAAlpha:        EMAAlpha,
		EMATimeConstant: PersonEMATimeConstant,
		EnterThreshold:  PersonEnterThreshold,
		ExitThreshold:   PersonExitThreshold,
		DwellBeforeGone: PersonDwellWindow,
		RateLimit:       RateLimit,
	}
}
