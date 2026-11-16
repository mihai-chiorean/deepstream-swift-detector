package restartstate

import (
	"testing"
	"time"
)

func TestPersonAlertFireTimeAndIdentityUseActualOverdueAdmission(t *testing.T) {
	dueAt := time.Date(2026, 8, 3, 12, 0, 15, 0, time.UTC)
	admittedAt := dueAt.Add(time.Second)
	if got := PersonAlertFireTime(dueAt, admittedAt); got != admittedAt {
		t.Fatalf("overdue fire time=%s, want admission %s", got, admittedAt)
	}
	wantID := "driveway/buffer/person#person-at-bike-1785758416000000000"
	if got := PersonAlertEventID("driveway/buffer/person", admittedAt); got != wantID {
		t.Fatalf("event id=%q, want %q", got, wantID)
	}
}

func TestPersonAlertFireTimeNeverPredatesDeadline(t *testing.T) {
	dueAt := time.Date(2026, 8, 3, 12, 0, 15, 0, time.UTC)
	if got := PersonAlertFireTime(dueAt, dueAt.Add(-time.Second)); got != dueAt {
		t.Fatalf("early observed fire time=%s, want due %s", got, dueAt)
	}
}
