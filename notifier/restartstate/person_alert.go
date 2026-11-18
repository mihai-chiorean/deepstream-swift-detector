package restartstate

import (
	"fmt"
	"time"
)

// PersonAlertFireTime returns the deterministic semantic fire time. A normal
// timer passes its deadline as eligibleAt and fires at that deadline; a restored
// overdue timer passes its admission time and fires there, never retroactively
// during the untrusted gap.
func PersonAlertFireTime(dueAt, eligibleAt time.Time) time.Time {
	if eligibleAt.Before(dueAt) {
		return dueAt
	}
	return eligibleAt
}

func PersonAlertEventID(streamKey string, firedAt time.Time) string {
	return fmt.Sprintf("%s#person-at-bike-%d", streamKey, firedAt.UnixNano())
}
