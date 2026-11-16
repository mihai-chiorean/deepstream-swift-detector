package restartstate

import (
	"testing"
	"time"
)

func TestAdmissionRequiresACompletedFrameAndBreaksContinuity(t *testing.T) {
	base := time.Date(2026, 8, 3, 12, 0, 0, 0, time.UTC)
	var admission Admission
	if admission.Pending() || admission.AdmitAfterFrame(true, base).Outcome != AdmissionUnchanged || admission.Break().Outcome != AdmissionUnchanged {
		t.Fatal("zero-value admission is not pending")
	}

	if err := admission.Adopt(base, 15*time.Second); err != nil {
		t.Fatal(err)
	}
	if !admission.Pending() {
		t.Fatal("adopt did not make restore pending")
	}
	if admission.AdmitAfterFrame(false, base.Add(time.Second)).Outcome != AdmissionUnchanged || !admission.Pending() {
		t.Fatal("skipped frame consumed pending restore")
	}
	resolution := admission.AdmitAfterFrame(true, base.Add(time.Second))
	if resolution.Outcome != AdmissionAdmitted || resolution.SavedAt != base || admission.Pending() {
		t.Fatal("completed frame did not consume pending restore")
	}

	if err := admission.Adopt(base, 15*time.Second); err != nil {
		t.Fatal(err)
	}
	if admission.Break().Outcome != AdmissionBroken || admission.Pending() {
		t.Fatal("continuity break did not discard pending restore")
	}
	if admission.Break().Outcome != AdmissionUnchanged {
		t.Fatal("repeated continuity break reported another discard")
	}
}

func TestAdmissionFreshnessBoundary(t *testing.T) {
	base := time.Date(2026, 8, 3, 12, 0, 0, 0, time.UTC)
	const maxAge = 15 * time.Second

	t.Run("exact-max-age-admitted", func(t *testing.T) {
		var admission Admission
		if err := admission.Adopt(base, maxAge); err != nil {
			t.Fatal(err)
		}
		if got := admission.BeforeFrame(base.Add(maxAge)); got.Outcome != AdmissionUnchanged {
			t.Fatalf("BeforeFrame exact boundary=%+v, want pending", got)
		}
		if got := admission.AdmitAfterFrame(true, base.Add(maxAge)); got.Outcome != AdmissionAdmitted || got.SavedAt != base {
			t.Fatalf("AdmitAfterFrame exact boundary=%+v, want admitted", got)
		}
	})

	t.Run("older-than-max-age-expired-before-frame", func(t *testing.T) {
		var admission Admission
		if err := admission.Adopt(base, maxAge); err != nil {
			t.Fatal(err)
		}
		if got := admission.BeforeFrame(base.Add(maxAge + time.Nanosecond)); got.Outcome != AdmissionExpired || got.SavedAt != base {
			t.Fatalf("BeforeFrame stale=%+v, want expired", got)
		}
		if admission.Pending() {
			t.Fatal("expired admission remained pending")
		}
	})
}

func TestAdmissionRejectsInvalidFreshnessInputs(t *testing.T) {
	var admission Admission
	if err := admission.Adopt(time.Time{}, time.Second); err == nil {
		t.Fatal("zero saved_at accepted")
	}
	if err := admission.Adopt(time.Now(), 0); err == nil {
		t.Fatal("non-positive max age accepted")
	}
}
