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
	// BikeEMATimeConstant makes the bike EMA wall-clock-aware:
	// 1-exp(-50ms/975ms) = 0.0500, the fixed alpha at 20 fps. Changing it
	// changes ProductionConfigSHA256, so older checkpoints are rejected and
	// the machine cold-starts once.
	BikeEMATimeConstant = 975 * time.Millisecond
	// BikeAsymmetricAttackAlpha is the shadow candidate's rising-edge alpha.
	// The release alpha equals the production EMA alpha so the experiment
	// isolates faster entry without delaying ABSENT/GONE. The asymmetric
	// candidate is sample-rate aware, not wall-clock aware, so comparisons are
	// only meaningful at a steady frame rate.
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
