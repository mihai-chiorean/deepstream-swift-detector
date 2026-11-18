package restartstate

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestLegacySnapshotOmitsMotorcycleObservationField(t *testing.T) {
	payload, err := json.Marshal(Snapshot{})
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(payload), "motorcycle_observation") {
		t.Fatalf("legacy snapshot changed shape: %s", payload)
	}
}
